---
name: hipdnn-exploratory-testing
description: "Time-boxed exploratory testing of hipDNN's public surface. Waves of black-box and white-box tester agents probe lane after lane, with extra focus on areas changed since a last-tested commit, and turn each confirmed defect into a ledger entry backed by a failing test at the pinned head and a fresh reviewer's audit. Device work runs through registered runners inside an approved job envelope. Cycles end in a report and the user decides whether to continue; state lives in JSON and TSV files so a run resumes after a crash or compaction. For a single PR or commit range, use hipdnn-deep-review."
argument-hint: "evidence:<dir> scratch:<dir> [repo:<dir>] [head:<commit>] [since:<commit>] [black-box:<N>] [white-box:<N>] [agents:<N>] [cores:<N>] [cycle-time:<d>] [wave-time:<d>] [grace:<d>] [runners:<name> <exe> [args]]... [install:<prefix>|none] [lanes:<id,-id>] [known:<file>]... [hazard-knowledge:<dir>] [contract-knowledge:<file>]... [terms:<file>]"
allowed-tools: Bash, Read, Write, Edit, Grep, Glob, Task
---

# hipDNN Exploratory Testing

`$SKILL` is the directory containing this `SKILL.md`. As orchestrator, follow [RUNBOOK.md](RUNBOOK.md): pin a commit, dispatch waves of tester agents across hipDNN's public surface, gate findings, triage regressions, run critical review, and report each cycle. Formats and schemas live in [report.md](report.md); testing and audit rules live in [policy.md](policy.md). Lane briefs live in `lanes/` (`lanes/common.md` plus 12 lane briefs), and role briefs live in [roles/scout.md](roles/scout.md), [roles/gate-reviewer.md](roles/gate-reviewer.md), [roles/triager.md](roles/triager.md), and [roles/critical-reviewer.md](roles/critical-reviewer.md).

Three standalone scripts in `$SKILL/scripts/` manage run state, runners, and the ledger:

- `xt_run.py` — run state (`run.json`), lane scoring, wave allocation, resume, and draft disposal.
- `xt_runner.py` — envelope-counted wrapper over registered runners (sole tester-callable script).
- `xt_ledger.py` — `ledger.json`, `LEDGER.md`, `known-blackbox.md`, `RUNS.tsv`, outcome updates, verdicts, and diffs.

On error, every script prints `<script> <command>: <message>` to stderr and exits `1`. The default build uses [hipdnn-superbuild](../hipdnn-superbuild/SKILL.md).

A run proceeds in time-boxed cycles (`testing` waves → `gating` → `triage` → `critical-review` → cycle report). The skill never declares itself done; after each report the user chooses to continue, expand, or stop.

## Prerequisites and host check

- Linux with `bash`, `git` 2.38+, authenticated read-only `gh`, and Python 3.10+ (Python 3.12+ when building `hipdnn-python`). Unless `install:none` is passed (with at least one registered runner), also requires ROCm, CMake, Ninja, GTest, and disk space for a host hipDNN build plus per-runner installs.
- At least one registered device runner; without one, device results remain `UNVERIFIED`.
- **Host check:** Confirm the host provides subagents, agent cancellation, and a way to list live agents. Without all three, stop and report the host as unsupported.

## Entry contract

Ask the user for any missing required input and record all values in `<run-dir>/run.json` via `xt_run.py init` ([report.md](report.md)).

| Input | `run.json` key | Default | Meaning |
|---|---|---|---|
| `evidence:` | `evidence` | required | `$EVIDENCE` directory outside the repo, readable/writable by all runners |
| `scratch:` | `scratch` | required | `$SCRATCH` directory for disposable clones, builds, and installs |
| `repo:` | `repo` | fresh clone under `$SCRATCH` | Existing full-history (non-shallow, non-partial) checkout used via `git clone --shared` to materialize the pinned `$SCRATCH` checkout; must remain intact for the run |
| `head:` | `head` | `origin/develop` | Pinned commit under test; later commits require a new run |
| `since:` | `since` | `null` (sweep) | Last-tested commit; non-ancestor resolves to `merge-base(since, head)` |
| `black-box:` | `black_box` | `3` | Black-box tester slots per wave |
| `white-box:` | `white_box` | `3` | White-box tester slots per wave |
| `agents:` | `agents` | `7` | Concurrent subagent cap (scouts, testers, gate reviewers, triagers, critical reviewers) |
| `cores:` | `cores` | `56` | Build CPU budget (Ninja + `HKP_PACK_JOBS` split 7:1 under `nice -n 19`) |
| `cycle-time:` | `cycle_time` | `6 h` | Wall-clock budget per cycle (setup runs before cycle 1) |
| `wave-time:` | `wave_time` | `60 min` | Wall-clock budget per tester wave |
| `grace:` | `grace` | `15 min` | Grace period past tester deadline before cancellation |
| `runners:` | `runners` | `{}` | Repeatable `<name> <exe> [fixed args...]` (a built-in `runners/local-gpu-runner.sh` is provided; see [runners/README.md](runners/README.md)); optional for host-only runs (`UNVERIFIED` device results); register multi-arch runners once per arch |
| `install:` | `install` | built at `head` | Prebuilt install prefix at `head` (skips default superbuild), or `none` (requires ≥1 runner; skips host install and builds via runners) |
| `lanes:` | `lanes_spec` | default 11 lanes | Comma list of lane IDs or `-<id>` exclusions (`T_TSAN` is optional) |
| `known:` | `known` | `[]` | Repeatable extra known-issue files |
| `hazard-knowledge:` | `hazard_knowledge` | `null` | Optional directory of per-provider property checklists |
| `contract-knowledge:` | `contract_knowledge` | `[]` | Repeatable files defining execution/data contracts for `DECISIONS.md` |
| `terms:` | `terms` | `null` | Optional private file of fixed strings forbidden in published outputs |

**Runner registration:** Each runner is invoked without a shell as `<exe> [fixed args...] <command> ...` with `XT_RUN_ID` set. Envelopes, locks, and job counters are tracked per registered runner name. Because `$SCRATCH` is not required to be runner-visible, `prepare` takes only `<head> <variant>`; source-building runners receive their source repo via `[fixed args...]` or runner-specific env/config and must resolve and build exact `<head>` in an isolated checkout/worktree.

## Rules and default install

- Never edit hipDNN source; write only under `$EVIDENCE` and `$SCRATCH`.
- Never execute remote writes (GitHub/Jira edits, pushes) or device jobs outside an explicitly approved cycle envelope (the user-approved limits for one cycle: the most jobs a runner may have running at the same moment, and the total jobs it may be sent during the cycle).
- Testers never spawn subagents, never build hipDNN, and access devices only via `xt_runner.py`.
- Redirect build and test output to log files; show only a short tail on failure.
- **Default install:** Without `install:`, build at `head` with [hipdnn-superbuild](../hipdnn-superbuild/SKILL.md) using `ROCm/TheRock` (`FLAGS.cmake`, `ml-libs/CMakeLists.txt`) release-parity feature flags and the exploratory-testing install layout, component list, DVC pull, and Python staging documented in [runners/README.md](runners/README.md) (record `install`, `install_flags`, and `therock_revision` in `run.json`). Create the kpack Python venv under `$SCRATCH`. With `install:none` (requires at least one runner), skip the host superbuild; all hipDNN and lane builds run via registered runners. When the orchestrator host and a local runner share OS/ROCm/Python and filesystem, passing that host-compatible prefix via `install:<prefix>` (or reusing it in the local runner's `prepare <head> default`) avoids building hipDNN twice.
