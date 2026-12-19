---
name: hipdnn-backlog-intake
description: "Defer out-of-scope, non-blocking hipdnn-deep-review findings into the shared knowledge-base append-only intake queue (`deferred-intake/`), and run fast pre-flight collision checks before coding. Keeps main Jira promote-only, drops SUGGESTIONs, deduplicates by path/symbol via append-only sighting files, and never blocks PR merge. Use after a deep-review round to capture eligible FUTURE WORK or human-deferred IMPORTANT items, or before starting edits to avoid duplicate work."
argument-hint: "[<evidence dir> <round> kb:<dir> [--dry-run] | preflight kb:<dir> paths:<path>...]"
allowed-tools: Bash, Read, Write, Edit, Grep, Glob
---

# hipDNN Backlog Intake

`$SKILL` is the directory containing this `SKILL.md`. Execute [RUNBOOK.md](RUNBOOK.md).
This companion skill keeps [hipdnn-deep-review](../hipdnn-deep-review/SKILL.md) read-only on
external trackers and keeps the main delivery Jira project strictly promote-only. Raw deferred
items live in an append-only `deferred-intake/` directory inside the shared, git-backed
knowledge-base repository (`<kb>`). Weekly deduplication, freshness checks, grouping and
promotion to Jira Stories live in [hipdnn-backlog-triage](../hipdnn-backlog-triage/SKILL.md).

Prerequisites: Python 3, `git`, and the sibling [hipdnn-deep-review](../hipdnn-deep-review/SKILL.md)
skill installed beside this one (for `reviewlib.py`, `partition.py`, `ledger.py` and `comments.py`).
Scripts read and write UTF-8 and LF whatever the host's locale. On Windows, invoke Python as
`python` or `py -3` rather than `python3`.

## Entry contract

Two modes — ask only for what is missing:

| Mode | Inputs |
|---|---|
| Intake (default) | `<evidence>`: deep-review `$EVIDENCE` directory; `<round>`: round number; `<kb>`: shared git-backed knowledge-base checkout (must have a configured git remote; never `/tmp` or `$EVIDENCE/knowledge`); optional `--dry-run` (inspect only, write nothing) |
| Pre-flight | `<kb>`: shared knowledge-base checkout; `<paths>`: one or more repository-relative paths to check for already-queued or in-flight promoted work before coding |

## Rules

- **Never block PR merge.** If `<kb>` is offline, lacks a remote, or the author skips intake,
  record `DEFERRED:UNFILED` in `LEDGER.md` (with `--offline-fallback`) and finish cleanly.
- **Mechanical eligibility.** Only pre-existing (`$BASE`) `FUTURE WORK` rows (`OPEN`,
  `UNVERIFIED`, or `ACCEPTED-RISK`) and human-approved `ACCEPTED-RISK` `IMPORTANT` rows are
  eligible. Drop `SUGGESTION` rows automatically; never defer `BLOCKING` rows or in-diff
  regressions introduced by the PR.
- **Single confirmation.** Present the extracted table once and ask for a single `[y/N]`
  approval before writing to `<kb>` or updating `LEDGER.md`. Require zero PM prose from the
  author and never assign the author as steward.
- **Leak gate.** Before writing to `<kb>`, require `comments.py check-sweep` to pass whenever
  the round has a `PIN.md` / `LEAK-sweep.md` record.
- **Append-only storage.** Never mutate an existing `deferred-intake/items/<item-id>.json`
  file; duplicate sightings append a new file under `deferred-intake/sightings/`. Never push
  to `<kb>`'s git remote without the user's approval.
