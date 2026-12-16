# Runbook: Exploratory Testing

Execute phases in order using `$SKILL/scripts/{xt_run.py,xt_runner.py,xt_ledger.py}` under `python3`. Always check each phase gate before advancing `status.phase` with `xt_run.py set-status`. Formats live in [report.md](report.md); rules live in [policy.md](policy.md).

Conventions: `<run-dir>` is `$EVIDENCE/runs/<run-id>/`, `<N>` is the cycle (`0` for setup, `1+` for execution), `<k>` is the run-wide wave number, `<lane>` is a lane ID, `<runner>` is a registered runner name (`<exe>` executable), `<draft>` is `Issue_<lane>_<nn>_<slug>`, `<head>` is the 40-char pinned SHA, `<repo>` is the pinned detached checkout under `$SCRATCH` (`<scratch>`, materialized either from `repo:` or a fresh full clone), `<evidence>` is `$EVIDENCE`, `<prefix>` is the install prefix (`<rev>` TheRock revision), `<agent-id>` is a host subagent ID, `<sev>` is a rubric severity, `<commit>` is an introducing SHA or `pre-window`/`unknown`, `<briefs>` is `$SKILL/lanes`, and `<ledger>` is `$EVIDENCE/ledger.json`. Redirect all build/test output to log files under `nice -n 19`.

## 1. Host check and crash recovery (`host-check`)

Confirm the host supports subagents, agent cancellation, and live-agent listing; otherwise stop.

To resume an interrupted run in `$EVIDENCE/runs/` whose `status.phase` is not `closed`, list live agent IDs from the host and run:

```bash
xt_run.py resume <run-dir> --live <agent-id>
```

Handle any `overrun: <lane> <reason>` lines first (step 7), then execute the printed `action`.

## 2. Pin (`pin`)

1. Collect missing [SKILL.md](SKILL.md) entry inputs (`since:` may suggest the newest `head` in `$EVIDENCE/RUNS.tsv`, never applied unasked). Materialize `<repo>` as a detached checkout under `$SCRATCH` with full git history. When optional `repo:` (`<source-repo>`) is supplied, verify `<source-repo>` is non-shallow (`false`), non-partial (no promisor remotes), and contains `<head>` (and `<since>` if given); resolve `<head>` (and `<since>`) to full 40-char SHAs (`<head-sha>` and `<since-sha>`) in `<source-repo>` first, then run `git clone --shared --no-checkout` and `checkout --detach` (requiring `<source-repo>` to remain intact and unpruned for the life of the run; fall back to a fresh full clone when `repo:` is omitted or `<source-repo>` fails those checks):

```bash
git -C <source-repo> rev-parse --is-shallow-repository
git -C <source-repo> config --get-regexp '^remote\..*\.promisor$'
git -C <source-repo> rev-parse --verify "<head>^{commit}"
git -C <source-repo> rev-parse --verify "<since>^{commit}"
git clone --shared --no-checkout <source-repo> <repo>
git -C <repo> checkout --detach <head-sha>
```

   When `since:` is given without `repo:`, `<since-sha>` resolves in `<repo>` after the fresh full clone.
2. Allocate `<run-id>` and initialize `<run-dir>/run.json`:

```bash
xt_ledger.py run-id <evidence> --head <head>
xt_run.py init <run-dir> --run <run-id> --head <head> --evidence <evidence> --scratch <scratch> --repo <repo> --runner "<name> <exe>"
```

3. Copy `$SKILL/harness/common/` to `<run-dir>/harness-common/` and `$SKILL/harness/SMOKE/` to `<run-dir>/lanes/SMOKE/`. Create empty `<run-dir>/CANDIDATES.md`, `<run-dir>/DEVICE-QUEUE.md`, and `<run-dir>/scope/`.
4. Record each runner's capabilities and render `<run-dir>/known-blackbox.md`:

```bash
xt_runner.py describe <run-dir> <runner> --record
xt_ledger.py render <ledger> --known-blackbox <run-dir>/known-blackbox.md
```

**Gate:** `run.json` is complete and every runner `describe` succeeded. Advance to `awaiting-envelope`.

## 3. Cycle envelope (`awaiting-envelope`)

Before cycle 1 and each subsequent cycle, ask the user to approve an envelope for each runner whose `describe` states `approval: per-cycle`. Present it in plain words, in this order, before showing any field names:

1. **Peak concurrency (most that can run at the same moment):** `at_once` jobs per runner and the sum across runners, with what one job occupies (machines, GPUs, whether a GPU is shared; from the runner's `limits` and `resources` lines).
2. **Duration and peak active capacity:** per-job `walltime` per runner and `cycle_time`, expressed as peak active capacity across the cycle.
3. **Cumulative cycle totals (not concurrent):** `tester_share` plus `orch_share` jobs per runner in total. Each job (`submit`, or `prepare` when it submits a build job) consumes one and is never returned when it finishes. Propose `2 * testers * waves` for `tester_share` and an equal `orch_share` (setup jobs count against cycle 1), then the arch/partition and payload.

Write `<run-dir>/c<N>/envelope.json` ([report.md](report.md)).

**Gate:** User approval recorded in `<run-dir>/c<N>/envelope.json`. Advance with `xt_run.py set-status <run-dir> --phase install --cycle 0` (or `--phase prepare --cycle 0` when `install:none`, or `testing --cycle <N> --wave <k>` on later cycles).

## 4. Install, prepare, smoke (`install`, `prepare`, `smoke`)

1. **Install:** If `install:none` (valid only with at least one registered runner), skip Step 4.1 and advance directly to Step 4.2 (`prepare`). If `install:<prefix>` is set, verify it instead of rebuilding. Otherwise, build at `<head>` into `$SCRATCH` ([SKILL.md](SKILL.md)). For both verified and newly built host installs, record install metadata:

```bash
xt_run.py init <run-dir> --update --install <prefix> --install-flags "<flags>" --therock-revision <rev>
```

2. **Prepare (`prepare`):** Run per runner and variant (`default`, `asan`, `tsan`):

```bash
xt_runner.py prepare <run-dir> <runner> --share orchestrator <head> <variant>
```

3. **Smoke (`smoke`):** Submit `<run-dir>/lanes/SMOKE` per runner with the printed `<install-id>` into a fresh `<out-dir>` at `<run-dir>/c<N>/out/smoke-<runner>-<seq>/` (`<seq>` is a unique sequence number), poll `status`, and `fetch` each `<job>`. If any smoke test hits `ERROR` with `timeout after <S>s`, retry `SMOKE` into a fresh `<out-dir>` with a larger `--timeout` (for example `300`, where `<S>` is the timeout in seconds), persist it via `xt_run.py init <run-dir> --update --runner-timeout <runner>=<S>`, and pass that `--timeout` to testers for `<runner>`. For each device runner, look up `SMOKE/Smoke.DeviceListLoadedEngines` in `<out-dir>/outcomes.tsv`, resolve column 7 (`<log>`) relative to `<out-dir>`, grep `^SMOKE_ENGINES: ` and `^SMOKE_DEVICE: ` (`host`, `pci`, `arch`, `gcn_arch`, `devices`, `start_ms`, `end_ms`) from `<out-dir>/<log>`, and record the sorted unique engine CSV `<csv>` (omitting host-only runners whose `DeviceListLoadedEngines` returned `SKIP`). For newly written or changed runners, optionally run a one-time qualification with `xt_runner.py check <run-dir> <runner> --install-id <id> [--concurrency]` (where `<id>` is the prepared `<install-id>`) rather than adding multi-job concurrency overhead to normal runs:

```bash
xt_runner.py submit <run-dir> <runner> --share orchestrator -- <install-id> <run-dir>/c<N>/out/smoke-<runner>-<seq>/ <run-dir>/lanes/SMOKE [--timeout <S>]
xt_runner.py status <run-dir> <runner> <job>
xt_runner.py fetch <run-dir> <runner> <job>
xt_run.py init <run-dir> --update --smoke-engines <runner>=<csv> [--runner-timeout <runner>=<S>]
xt_runner.py check <run-dir> <runner> --install-id <id> [--concurrency]
```

**Gate:** Device runners require `PASS` on every smoke outcome, `SMOKE_DEVICE` `arch` matching `describe.<runner>.arch`, and non-empty `SMOKE_ENGINES`; host-only runners require `PASS` on `test_python_import`, allow `SKIP` on `Smoke.Device*`, `test_device_*`, and `Smoke.HostConvGraphBuildsAndPlans` (when it skips with `HOST-ONLY LIMIT`), and forbid any `FAIL`/`ERROR`. Advance to `scope`.

## 5. Scope (`scope`)

1. Score changed files into `<run-dir>/scope/digest.md` (note any `unmatched:` warnings for new components outside the 12 lanes):

```bash
xt_run.py score <run-dir> --repo <repo> --briefs <briefs> --digest <run-dir>/scope/digest.md
```

2. With `since:`, spawn 2 scouts (`Black-Box` and `White-Box`) per [roles/scout.md](roles/scout.md) to write `<run-dir>/scope/focus-black-box.md` and `<run-dir>/scope/focus-white-box.md`. Apply tier bumps via `xt_run.py set-tier` (including bumping `BB_Ops_Spatial` `+1` when `dnn-providers/hip-kernel-provider` changes touch conv/norm/pointwise/resample):

```bash
xt_run.py set-tier <run-dir> <lane> --bump +1 --reason "<reason>"
```

**Gate:** `run.json` lane scores and tiers are set. Advance to `regress`.

## 6. Carry-over and regress (`regress`)

If an earlier run exists at `<prev-run-dir>`:

1. For each active `<lane>`, copy `<prev-run-dir>/lanes/<lane>/` into `<run-dir>/lanes/<lane>/` excluding `disposed/`.
2. Submit one orchestrator regress batch per runner covering carried probes and all non-terminal `$EVIDENCE/ledger.json` tests (`FIXED` included; disposed `DISMISSED` and `MERGED:*` entries excluded), then `fetch` each job.
3. Diff against `<prev-run-dir>` to surface changed probe outcomes and lane-level `ERROR` rows (`build`, `.listing`, `.collect`), update `<ledger>`, and refresh `<run-dir>/known-blackbox.md`:

```bash
xt_ledger.py diff-outcomes --earlier-run <prev-run-dir> <outcomes.tsv>
xt_ledger.py update <ledger> <outcomes.tsv> --head <head> --repo <repo>
xt_ledger.py render <ledger> --known-blackbox <run-dir>/known-blackbox.md
```

Reopen any carried checklist items in `<lane>/COVERAGE.md` whose probes regressed or errored.

**Gate:** Ledger and `known-blackbox.md` match the regress batch. Advance to `testing` at cycle `1`, wave `1`.

## 7. Wave loop (`testing`) and overrun recovery

Before each wave `<k>`, confirm cycle time remains and at least one runner has `tester_share - tester_used > 0` (or `approval: none`, or `--host-only`). If `$SKILL/harness/common/` changed since pin, refresh `<run-dir>/harness-common/` before starting the wave.

1. Allocate lanes (`next-wave` prints `none` if no lane is eligible; when `next-wave` prints `none`, advance via `xt_run.py` `set-status` to `critical-review` and go to step 10):

```bash
xt_run.py next-wave <run-dir> --wave <k>
```
```bash
xt_run.py set-status <run-dir> --phase critical-review --cycle <N>
```

2. For each allocated `<lane>` lacking `<run-dir>/lanes/<lane>/`, copy `$SKILL/harness/_TEMPLATE/` there.
3. Spawn one tester per allocated lane (scoped strictly to `xt_runner.py` for device work; include any calibrated per-runner `--timeout` from `run.json["runner_timeouts"]`; black-box packets receive `known-blackbox.md` and public focus items only). Immediately record the agent ID and `<deadline>` (UTC):

```bash
xt_run.py lane-state <run-dir> <lane> testing --agent <agent-id> --deadline <deadline>
```

4. When a tester returns, mark its lane `idle`: `xt_run.py lane-state <run-dir> <lane> idle`.
5. **Overrun recovery:** At `deadline + grace` (or when `xt_run.py resume` reports `overrun:`), cancel any live overrun agent, mark `overrun`, reset unpromoted partial drafts, and return the lane to `idle`:

```bash
xt_run.py lane-state <run-dir> <lane> overrun
xt_run.py lane-state <run-dir> <lane> idle
```

**Gate:** Zero lanes remain `testing` or `overrun`. Advance to `gating`.

## 8. Gate (`gating`)

Execute in strict order:

1. **Reconcile and fetch unfetched tester jobs:** Run `reconcile` for every registered runner; stop immediately on `unlisted:` (exit 1). Fetch every `unfetched:` tester job:

```bash
xt_runner.py reconcile <run-dir> <runner>
xt_runner.py fetch <run-dir> <runner> <job>
```

2. **Submit and fetch gate drafts:** Submit new drafts and retained attempt-1 `--error` drafts per runner and variant into a fresh `<out-dir>` at `<run-dir>/c<N>/out/<slug>-<seq>/` (where `<slug>` identifies the batch and `<seq>` is a unique sequence number) via `xt_runner.py submit --share orchestrator`, wait via `xt_runner.py status`, and collect via `xt_runner.py fetch` before computing verdicts:

```bash
xt_runner.py submit <run-dir> <runner> --share orchestrator -- <install-id> <out-dir> '<run-dir>/lanes/<lane>:<draft>.*:test_<draft>*'
xt_runner.py status <run-dir> <runner> <job>
xt_runner.py fetch <run-dir> <runner> <job>
```

3. **Check `SKIP`/`ERROR` vs. `COVERAGE.md`:** Inspect both `fetch` stdout (`skipped:` / `errored:` lines) and all wave tester-fetched `<run-dir>/c<N>/jobs/<job>/outcomes.tsv` files so already-fetched tester `SKIP`/`ERROR` rows on draftless waves are never missed; reopen any freeform `COVERAGE.md` item falsely checked off on a `SKIP` or `ERROR`.
4. **Verdict and cold audit:** For each lane with drafts, compute combined per-arch verdicts and spawn a fresh cold [roles/gate-reviewer.md](roles/gate-reviewer.md):

```bash
xt_ledger.py verdict <lane> <draft> <outcomes.tsv>
```

5. **Promote before dispose:** For every audited `FAIL` draft, (a) run `xt_ledger.py add` to allocate and print `<id>`, (b) write `$EVIDENCE/issues/<id>.md` from `$SKILL/harness/issues/TEMPLATE.md`, and (c) run `xt_ledger.py update` — all **before** calling `xt_run.py dispose --ledger <ledger>`:

```bash
xt_ledger.py add <ledger> --title "<title>" --severity <sev> --reachable <yes|no> --lane <lane> --test <draft> --arch <arch> --head <head>
xt_ledger.py update <ledger> <outcomes.tsv> --head <head> --repo <repo>
```

   For non-promoted drafts, record notes in `<lane>/NOTES.md` or `<run-dir>/CANDIDATES.md`, then dispose: use `--error` on `ERROR` verdicts (retains draft on attempt 1 for retry; moves to `disposed/` at attempt 2) and `--final` on `PASS`/duplicate/bad-assertion/out-of-scope drafts:

```bash
xt_run.py dispose <run-dir> <lane> <draft> --ledger <ledger> --error
xt_run.py dispose <run-dir> <lane> <draft> --ledger <ledger> --final
```

6. **Refresh, reconcile, and advance:** Render `<run-dir>/known-blackbox.md` (`xt_ledger.py render`), check `contract-knowledge:` and record unresolved `NOTES.md` `## Decisions needed` in `$EVIDENCE/DECISIONS.md`, mark finished lanes `done` if complete, re-run `xt_runner.py reconcile <run-dir> <runner>` clean (`ok`) so `<run-dir>/c<N>/gate/reconcile-<runner>.txt` reflects the final state, and advance to `triage`.

## 9. Triage (`triage`)

Spawn [roles/triager.md](roles/triager.md) per lane batch of new findings. Record `introduced` and `window` in `$EVIDENCE/issues/<id>.md` and `<ledger>`:

```bash
xt_ledger.py update <ledger> --set-triage <id> --introduced "<commit>" --window <window>
```

If cycle time and tester budget remain, advance to `testing` wave `<k+1>` and return to step 7; otherwise advance to `critical-review` and proceed to step 10:

```bash
xt_run.py set-status <run-dir> --phase critical-review --cycle <N>
```

## 10. Critical review (`critical-review`)

1. **Cold review:** Spawn a fresh cold [roles/critical-reviewer.md](roles/critical-reviewer.md) over every entry `<id>` in `$EVIDENCE/ledger.json` with `status == "OPEN"` and `review_verdict == ""` (leaving `PENDING-DEVICE`, `UNVERIFIED`, and `UNCONFIRMED` in `## Pending device work`), passing prior-cycle `OPEN` and `DISMISSED` ledger entries plus candidate prior-cycle `OPEN` `$EVIDENCE/issues/<id>.md` files as read-only dedup context, **only if** `<run-dir>/c<N>/critical-review.md` does not already exist for those entries. Immediately persist the raw reviewer reply to `<run-dir>/c<N>/critical-review.md` **before** mutating any ledger or issue file. (When 0 entries qualify and no prior `<run-dir>/c<N>/critical-review.md` exists, skip spawning the reviewer and run item 2 below (idempotent reconciliation).)
2. **Idempotent reconciliation (always runs on entry and crash resume):**
   - Pre-validate `<run-dir>/c<N>/critical-review.md` before mutating `<ledger>`: verify no `--merged-into` target is itself `dismissed` or `merged` (if violated, halt and fix `<run-dir>/c<N>/critical-review.md` first). Apply `confirmed`, `adjusted`, and `dismissed` verdicts before `merged` verdicts.
   - From `<run-dir>/c<N>/critical-review.md`, run `xt_ledger.py review` for each audited entry `<id>` whose `review_verdict == ""` (skipping `xt_ledger.py review` for entries already recorded), with `<verdict>`, optional `--severity <sev>` (required on `adjusted`), optional `--component <comp>`, optional `--merged-into <XT-NNN>` (required on `merged`), and non-empty `--reason "<reason>"`. Then reconcile `- Severity:`, `- Status:`, and `## Critical review` in `$EVIDENCE/issues/<id>.md` for audited entries in `<run-dir>/c<N>/critical-review.md` (covering crash resume after `xt_ledger.py review`); for any already-reviewed prior-cycle survivor referenced by a `merged` verdict, append only the merged-duplicate addendum under its existing `## Critical review` block without overwriting `- Severity:`, `- Status:`, or prior `## Critical review` prose.
   - For every `DISMISSED` or `MERGED:*` entry whose draft files still exist in `<run-dir>/lanes/<lane>/drafts/`, run `xt_run.py` `dispose`.
   - Refresh `<run-dir>/known-blackbox.md` via `xt_ledger.py` `render`.
   - Run `xt_runner.py summary <run-dir> --cycle <N>` and write `<run-dir>/c<N>/REPORT.md` with mandatory top-level `## Device verification status` above `## Findings` containing the per-runner status and any `WARNING:` banners verbatim, scoping `### Actionable findings` to entries audited as `confirmed` or `adjusted` in cycle `N` from `<run-dir>/c<N>/critical-review.md` — keeping any summary of prior-run carried `OPEN` entries in a separate subsection or note so `RUNS.tsv` `--findings` never double-counts them — sourcing `### Culled and merged findings` from `<run-dir>/c<N>/critical-review.md`, and listing per-runner `smoke_engines`. Advance to `awaiting-user`:

```bash
xt_ledger.py review <ledger> <id> --verdict <verdict> [--severity <sev>] [--component <comp>] [--merged-into <XT-NNN>] --reason "<reason>"
xt_run.py dispose <run-dir> <lane> <draft> --ledger <ledger> --final
xt_ledger.py render <ledger> --known-blackbox <run-dir>/known-blackbox.md
xt_runner.py summary <run-dir> --cycle <N>
xt_run.py set-status <run-dir> --phase awaiting-user --cycle <N>
```

## 11. Cycle report and user decision (`awaiting-user`)

Present `<run-dir>/c<N>/REPORT.md` ([report.md](report.md)), including any unresolved `$EVIDENCE/DECISIONS.md` questions under `## Decisions needed`. The user chooses:

- **Continue:** Advance to `awaiting-envelope` for cycle `N+1` (step 3).
- **Expand:** Patch slots/runners/time via `xt_run.py init --update` or add lanes via `xt_run.py add-lane <run-dir> <lane> --briefs <briefs>`. For each newly added runner, run `xt_runner.py describe <run-dir> <runner> --record` (and obtain cycle envelope approval when `approval: per-cycle`) before `prepare` and `smoke`; after smoke on each newly added device runner, extract `SMOKE_ENGINES:` and record `--smoke-engines <runner>=<csv>` as in step 4.
- **Stop:** Compute `--findings <count>` as the count of unique entries listed under `### Actionable findings` across `<run-dir>/c1/REPORT.md`..`<run-dir>/c<N>/REPORT.md` whose current `status` in `$EVIDENCE/ledger.json` is neither `DISMISSED` nor `MERGED:*`, then append the run summary (passing optional `<since>` and `<window-start>` from `run.json` when scoped) and close:

```bash
xt_ledger.py runs-append <evidence>/RUNS.tsv --run <run-id> --head <head> [--since <since>] [--window-start <window-start>] --cycles <N> --lanes-worked <count> --findings <count>
xt_run.py set-status <run-dir> --phase closed --cycle <N>
```
