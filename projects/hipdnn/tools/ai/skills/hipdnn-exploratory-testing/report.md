# Formats and Contracts

All persistent state is stored in UTF-8 JSON (`"schema_version": 2`, `indent=2`, `sort_keys=True`, atomic temp-file + `os.replace` under `flock`), TSV, or Markdown files so any run resumes cleanly across sessions. Timestamps are UTC (`YYYY-MM-DDTHH:MM:SSZ`).

## Directory layout

Under `<evidence>`, each run directory is named `<YYYYMMDD>-<head12>-<n>` (`<YYYYMMDD>` UTC date, `<head12>` 12-char pinned SHA prefix, `<n>` per-day counter).

```text
<evidence>/
  ledger.json, LEDGER.md, issues/XT-NNN.md, DECISIONS.md, RUNS.tsv
  runs/<YYYYMMDD>-<head12>-<n>/
    run.json, .lock-run, .lock-runner-<runner>, CANDIDATES.md, DEVICE-QUEUE.md, known-blackbox.md
    scope/           digest.md, focus-black-box.md, focus-white-box.md
    harness-common/  copy of $SKILL/harness/common/ at pin
    lanes/SMOKE/     copy of $SKILL/harness/SMOKE/ at pin
    lanes/<lane>/    COVERAGE.md, NOTES.md, harness project, drafts/, disposed/
    c<N>/            envelope.json, critical-review.md, REPORT.md, gate/reconcile-<runner>.txt, jobs/<job>/, out/
```

## JSON schemas (`schema_version: 2`)

### `<run-dir>/run.json` (lock: `<run-dir>/.lock-run`)

Written by `xt_run.py` and `xt_runner.py describe --record`.

```json
{
  "schema_version": 2,
  "run": "<YYYYMMDD>-<head12>-<n>",
  "head": "<40-char sha>", "since": null, "window_start": null, "window_note": "",
  "black_box": 3, "white_box": 3, "agents": 7, "cores": 56,
  "cycle_time": "6 h", "wave_time": "60 min", "grace": "15 min",
  "lanes_spec": [], "repo": "<repo>", "install": "", "install_flags": "", "therock_revision": "",
  "runners": {"<name>": ["<exe>", "<fixed-arg>"]},
  "runner_timeouts": {},
  "smoke_engines": {"<name>": ["<engine>"]},
  "describe": {"<name>": {"arch": "gfx942", "variants": "default,asan,tsan", "approval": "per-cycle", "limits": "jobs-at-once=2 walltime=04:00:00", "latency": "async"}},
  "known": [], "hazard_knowledge": null, "contract_knowledge": [],
  "evidence": "<evidence>", "scratch": "<scratch>", "terms": null,
  "status": {"cycle": 0, "phase": "pin", "wave": 0},
  "draft_errors": {},
  "lanes": {
    "<lane>": {"kind": "black-box|white-box", "risk": 1, "score": 0, "tier": "high|med|low|none", "tier_reason": "", "waves_worked": 0, "last_wave": 0, "state": "idle|testing|overrun|done", "agent": "", "deadline": ""}
  }
}
```

Valid `status.phase` values (14): `host-check`, `pin`, `awaiting-envelope`, `install`, `prepare`, `smoke`, `scope`, `regress`, `testing`, `gating`, `triage`, `critical-review`, `awaiting-user`, `closed`. `run.json["repo"]` records the pinned `$SCRATCH` checkout path, or `""` when not set. `runner_timeouts` (`dict[str, int]`) records per-runner test timeout overrides in seconds. `describe.<name>.limits` preserves the runner's string verbatim; conventional keys are `jobs-at-once=<N> walltime=<HH:MM:SS>` (`walltime` is per-job walltime; both are informational to normal cycle enforcement, and `jobs-at-once` is used as fallback by `xt_runner.py check --concurrency` when `approval: none`). `smoke_engines` (`dict[str, list[str]]`) records the sorted unique loaded engine names per device runner from `SMOKE/Smoke.DeviceListLoadedEngines`.

### `<run-dir>/c<N>/envelope.json` (lock: `<run-dir>/c<N>/jobs/.lock-envelope`)

```json
{
  "schema_version": 2,
  "runners": {
    "<name>": {"approved": 8, "walltime": "04:00:00", "at_once": 2, "tester_share": 4, "orch_share": 4, "tester_used": 0, "orch_used": 0}
  }
}
```

| Field | Meaning | Freed when a job finishes? |
|---|---|---|
| `at_once` | Most unfinished jobs (`submitted`, `queued`, or `running`) allowed concurrently on this runner | Yes |
| `tester_share`, `orch_share` | Cumulative total jobs testers / orchestrator may submit to this runner in cycle `N` | No; each job (`submit`, or `prepare` when it submits a build job) counts once and is never returned |
| `tester_used`, `orch_used` | Cumulative jobs submitted so far in cycle `N` | n/a |
| `approved` | Informational (not read by scripts): `tester_share + orch_share` | n/a |
| `walltime` | Informational (not read by scripts): per-job walltime (`HH:MM:SS`) | n/a |

### `<run-dir>/c<N>/jobs/<job>/job.json` (lock: `<run-dir>/.lock-runner-<runner>`)

```json
{
  "schema_version": 2,
  "runner": "<name>", "share": "tester|orchestrator",
  "state": "submitted|queued|running|done|failed|fetched",
  "submitted": "<UTC>", "out": "<out-dir>", "lanes": ["<lane>"]
}
```

`xt_runner.py status` never downgrades `state` once `"fetched"`.

### `$EVIDENCE/ledger.json` (lock: `$EVIDENCE/.lock-ledger`)

```json
{
  "schema_version": 2,
  "entries": [
    {
      "id": "XT-001", "title": "...", "severity": "Critical|High|Medium|Low",
      "reachable": "yes|no", "lane": "<lane>",
      "status": "OPEN|FIXED@<h12>|UNCONFIRMED|PENDING-DEVICE|UNVERIFIED|DISMISSED|MERGED:<XT-NNN>",
      "arches": [{"arch": "gfx942", "state": "OPEN|PASS|NOT-RUN", "reason": "", "head": "<h12>"}],
      "introduced": "", "window": "", "test": "Issue_<lane>_<nn>_<slug>", "known_ref": "",
      "component": "", "review_verdict": "", "review_note": ""
    }
  ]
}
```

## Generated Markdown, TSV, and text records

| File | Format / Columns | Writer / Notes |
|---|---|---|
| `$EVIDENCE/LEDGER.md` | 13-col table: `id title severity reachable lane status arches introduced window test known-ref component review` | `xt_ledger.py` on every write; starts with `<!-- Generated from ledger.json — do not edit by hand -->` |
| `<run-dir>/known-blackbox.md` | 9-col table: `id title severity reachable lane status arches test known-ref` (omits `introduced`, `window`, `component`, `review`; `status` exposes `DISMISSED` and `MERGED:<XT-NNN>`) | `xt_ledger.py render`; same generated header |
| `$EVIDENCE/RUNS.tsv` | 8-col TSV: `run head since window_start date cycles lanes_worked findings` | Append-only via `xt_ledger.py runs-append` |
| `outcomes.tsv` | 7-col headerless TSV: `<lane>/<name>\t<head>\t<arch>\t<variant>\t<PASS\|FAIL\|SKIP\|ERROR>\t<seconds>\t<log>` | Produced by runner `fetch` (validated and summarized by `xt_runner.py fetch`); evaluated by `xt_ledger.py` (`update`, `verdict`, `diff-outcomes`); never parsed by `xt_run.py` |
| `<lane>/COVERAGE.md` | Freeform Markdown checklist (`## Focus`, `## Checklist`, `- [ ]` / `- [x]`) | Tester-owned; never machine-parsed |
| `<lane>/NOTES.md` | Probe log lines `- <UTC> <item>: <result>` and `## Decisions needed` | Tester-owned |
| `<run-dir>/CANDIDATES.md` | Table `lane entry_point observation arch` (public names only; unconfirmed rows start with `not confirmed:`) | Tester / orchestrator |
| `<run-dir>/DEVICE-QUEUE.md` | Table `request lane test arch variant runner status job` | Tester / orchestrator |
| `$EVIDENCE/DECISIONS.md` | Table `id question ruling grounding lanes` | Orchestrator |
| `<run-dir>/c<N>/critical-review.md` | Cold critical-review verdict table and per-entry `## Critical review` blocks | Orchestrator (persisted verbatim from Critical Reviewer before ledger/issue reconciliation) |
| `<run-dir>/c<N>/REPORT.md` | Sections: `## Device verification status` (mandatory top-level section above `## Findings`, sourced from `xt_runner.py summary`), `## Findings` (`### Actionable findings` scoped strictly to entries audited as `confirmed` or `adjusted` in cycle `N` from `c<N>/critical-review.md`, any summary of prior-run carried `OPEN` entries in a separate subsection/note so `RUNS.tsv` `--findings` never double-counts them, `### Culled and merged findings` sourced from `c<N>/critical-review.md` for cycle `N`, plus per-runner `smoke_engines`), `## Coverage`, `## Waves`, `## Pending device work`, `## Decisions needed` | Orchestrator |
| `<run-dir>/c<N>/gate/reconcile-<runner>.txt` | `unlisted:`, `unreported:`, `unfetched:` lines, or `ok` | `xt_runner.py reconcile` |
| `$EVIDENCE/issues/XT-NNN.md` | Sections from `$SKILL/harness/issues/TEMPLATE.md` | Orchestrator + triager (orchestrator writes `## Critical review` from `c<N>/critical-review.md`) |

## Runner CLI contract

Runners execute without a shell (`<exe> [fixed args...] <command> ...`) with `XT_RUN_ID` set. Concurrent jobs on a runner must each receive an exclusive GPU unless `describe` explicitly declares `gpu-sharing: shared`, and `jobs-at-once` in `limits` must reflect real concurrent capacity. See [runners/README.md](runners/README.md) for the reference `runners/local-gpu-runner.sh` implementation, install layout, and `xt_runner.py check` qualification:

- `describe`: prints `arch`, `variants`, `approval` (`none` or `per-cycle`), `limits` (conventionally `jobs-at-once=<N> walltime=<HH:MM:SS>`), `latency` (`sync` or `async`), and optional `resources` (human-readable per-job footprint) and `gpu-sharing` (`exclusive` or `shared`, default `exclusive`).
- `prepare <head> <variant>`: prepares an install passing `lanes/SMOKE` for arch/variant and prints `<install-id>`. Because `$SCRATCH` is not required to be runner-visible, `prepare` takes only `<head> <variant>`; source-building runners receive their source repo location via registered `[fixed args...]` or runner-specific env/config and must resolve and build exact commit `<head>` into an isolated checkout/worktree (verifying `rev-parse HEAD == <head>`, fetching `<head>` or failing non-zero if absent rather than building an arbitrary working tree). `prepare` is idempotent and may reuse runner-managed build caches (`ccache` or locked per-variant incremental build directories) internally, provided every `<head>` installs into a clean, isolated prefix (never additive `cmake --install` over an existing prefix, which leaves stale engine `.so` plugins and descriptor trees). See [runners/README.md](runners/README.md) for the required install layout. In envelope accounting, `prepare` still passes the upfront admission check unless `approval: none`, and counts `0` jobs when no new job appears in `list` (for example, reusing an existing install or building locally) or `1` job per newly listed job.
- `submit <install-id> <out-dir> <lane-dir>[:<filter>]... [--env K=V]... [--timeout S]`: snapshots each `<lane-dir>` at submit time (later edits do not affect the queued job), builds against `<install-id>`, runs tests in isolated cache dirs, and prints `<job>`. An `async` runner returns promptly (with the job `queued` or `running`) and never blocks waiting for hardware (`xt_runner.py` holds `.lock-runner-<runner>` across `submit`); a `sync` runner runs inline; a request the runner or cluster can never satisfy exits non-zero with a clear message.
- `status <job>`: prints `queued`, `running`, `done`, or `failed` for that job only (not for any enclosing cluster allocation); `done` means the job completed (for `submit` jobs, `fetch` can write a valid `outcomes.tsv`).
- `fetch <job>`: writes `outcomes.tsv` and logs into `<out-dir>` and exits `0` for both `done` and `failed` jobs once valid 7-col `outcomes.tsv` is written (non-zero exit means retrieval itself failed). Exits non-zero and writes nothing if the job is not yet `done` or `failed`.
- `list`: prints job IDs submitted to this runner for `XT_RUN_ID` (excluding other registered runners even when they share a state directory).
