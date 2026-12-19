# Runbook: hipDNN Backlog Intake

Variables: `$SKILL` is this skill's directory; `<evidence>` is the deep-review evidence
directory; `<round>` is the round number; `<kb>` is the shared git-backed knowledge-base
checkout; `<ids>` is an optional comma-separated subset of finding IDs; `<path>` is a
repository-relative path to check during pre-flight. All commands use
`scripts/backlog_intake.py` (`python` or `py -3` on Windows).

## Storage layout

Deferred intake lives outside `<kb>/<KEY>-r<N>/` and uses `.json` files so it never collides
with [hipdnn-deep-review](../hipdnn-deep-review/RUNBOOK.md) Orient discovery (`<slug>.md`) or
`LEAK-sweep` timestamps:

```text
<kb>/deferred-intake/
  items/<item-id>.json                    # written once on first sighting
  sightings/<item-id>__<source-key>.json  # appended on duplicate sightings
  closed/<item-id>.json                   # appended at weekly triage
```

An item's `seen-count` is `1 + count(sightings/<item-id>__*.json)`.

## Mode 1: Capture after a deep-review round

### 1. Validate the store and extract eligible items

Verify `<kb>` is a shared git checkout with a remote, then extract eligible rows (full
finding blocks from `r<round>/lanes/*.md` + `PIN.md`, not truncated ledger claims) and check
`<kb>/deferred-intake/` for existing matches:

```bash
python3 "$SKILL/scripts/backlog_intake.py" check-store "<kb>"
python3 "$SKILL/scripts/backlog_intake.py" extract "<evidence>" <round> --kb "<kb>"
```

- If `LEDGER.md` lacks a standard `## Findings` table, `extract` prints a warning and exits 0
  with nothing to file.
- If `check-store` fails because `<kb>` is local-only or offline, offer `--offline-fallback`
  in step 3 so eligible rows can still be marked `DEFERRED:UNFILED` without stalling PR merge.

### 2. Present the single confirmation table

Show the user one compact table:

`ID | Tier | Risk | Areas | Match (NEW or SIGHTING:<item-id>) | Claim`

Note how many `SUGGESTION` rows were dropped automatically and confirm that no `BLOCKING` or
in-diff `IMPORTANT` rows are included. Ask for one `[y/N]` decision (or an explicit `<ids>`
subset). If `--dry-run` was requested, stop after running step 3 with `--dry-run`.

### 3. Commit approved items and update `LEDGER.md`

Preview first when `--dry-run` is active, otherwise write the append-only JSON files and
record `DEFERRED:<item-id>` in `LEDGER.md`:

```bash
python3 "$SKILL/scripts/backlog_intake.py" commit "<evidence>" <round> --kb "<kb>" --update-ledger [--ids <ids>] [--dry-run] [--offline-fallback]
```

`commit` runs `comments.py check-sweep` automatically when `r<round>/PIN.md` exists; if the
sweep is missing or stale, stop and ask the user to run the `LEAK` sweep first.

### 4. Sync `<kb>` (only with user approval)

Print the exact git commands to publish the new append-only files to `<kb>`'s remote, and run
them only after the user approves the push:

```bash
git -C "<kb>" add deferred-intake/
git -C "<kb>" commit -m "intake: defer findings from round <round>"
git -C "<kb>" pull --rebase && git -C "<kb>" push
```

## Mode 2: Pre-flight collision check (before coding)

Run before starting opportunistic fixes or cross-project cleanups so concurrent developers'
agents do not duplicate queued or in-flight stewarded work:

```bash
python3 "$SKILL/scripts/backlog_intake.py" preflight --kb "<kb>" --paths <path>
```

`preflight` scans both open `deferred-intake/items/` entries and `deferred-intake/closed/`
entries whose `resolution` is `promoted` (active Jira Story / steward work in flight). If a
matching item already exists, leave the pre-existing issue untouched and stay scoped to the
current task.
