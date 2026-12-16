# Runbook: hipDNN Backlog Triage

Variables: `$SKILL` is this skill's directory; `<kb>` is the shared git-backed knowledge-base
checkout; `<repo>` is the `rocm-libraries` checkout; `<ref>` is the target git ref (usually
`develop` or `HEAD`); `<days>` is the expiry window (default `30`); `<out>` is an optional
output file for the triage brief; `<ids>` is a comma-separated list of intake item IDs;
`<jira-key>` is the promoted main-project Jira Story key; `<steward>` is the opt-in steward;
`<budget-tag>` is the capacity-budget or milestone label; `<note>` is a short closure note;
`<item-id>` is one intake item ID. All commands run `scripts/backlog_triage.py` (`python` or
`py -3` on Windows).

## 1. Scan `<kb>/deferred-intake/` against `<repo>`

Fetch `<kb>` and `<repo>` if the user wants the latest remote state, then run `scan` (or
`brief` directly) to classify every open item:

```bash
python3 "$SKILL/scripts/backlog_triage.py" scan --kb "<kb>" --repo "<repo>" --ref "<ref>" --expire-days <days> --json
python3 "$SKILL/scripts/backlog_triage.py" brief --kb "<kb>" --repo "<repo>" --ref "<ref>" --expire-days <days> --out "<out>"
```

Pass `--evidence-dirs` with one or more local review directories when you also want to
surface `DEFERRED:UNFILED` rows from offline or skipped rounds.

`scan` assigns every open item one freshness state:

| State | Meaning | Default triage action |
|---|---|---|
| `still-present` | All cited paths exist at `<ref>` and line ranges are in bounds | Eligible for candidate work blocks |
| `drifted` | Cited files exist (or source PR is merged) but line anchors moved | Eligible; note re-anchor needed before coding |
| `waiting-on-source-PR` | Cited files are absent at `<ref>` and source PR is not yet merged to `<ref>` | Hold — do not assign and do not auto-close |
| `file-missing` | Cited files are absent at `<ref>` even though the source PR merged | Verify and recommend closing as `resolved-on-develop` |

Items older than `<days>` are flagged for `expired` auto-closure unless re-sighted recently.
Any `(area, kind, lane)` cluster with `total_sightings >= 3` is flagged as a **Shift-Left
CI/Lint Gate Candidate**.

## 2. Polish plain-English impact summaries

Read the generated brief (`<out>` or stdout). For each proposed candidate block, verify the
evidence against `<repo>` at `<ref>` and write a concise 1–2 sentence **plain-English impact
summary** (customer, reliability, CI, or release consequence — never raw SHA/line dumps).
Keep each block <=5 items (target <=500–600 LOC) and homogeneous in risk class.

## 3. Present the 1-page Triage Brief (10-minute weekly gate)

Present the brief to the rotating human facilitator in this order:
1. **Auto-close candidates** (`resolved-on-develop` and >`<days>` `expired`).
2. **Shift-Left CI/Lint candidates** (`>=3x` recurring patterns).
3. **Ranked candidate work blocks** (`seen-count >= 2` and `defect`/`test-gap` first), each
   with its CI tier (`quick` vs `standard`/`external`) and whether cross-project owner
   sign-off is required.
4. **Held `waiting-on-source-PR`** items and any surfaced `DEFERRED:UNFILED` rows.

Ask the human for explicit decisions:
- Which stale/expired/low-value `<ids>` to close.
- Whether WIP and the 10–15% debt budget allow promoting 0, 1, or more blocks (auto-skip if
  full).
- For each approved block: the opt-in `<steward>`, receiving area-owner sign-off (if
  cross-project), and `<budget-tag>`.

Stop here if `--dry-run` was requested.

## 4. Promote approved blocks and record closures (approval required)

1. For each approved block, mint **one** clean Jira Story in the main delivery project
   (plain-English impact summary, `<budget-tag>`, linked intake IDs, CI tier, and steward
   execution checklist: Draft PR + local `M1` proof before GPU CI for `defect`/`test-gap`/
   `cross-project`; `quick` CPU-only for `hygiene`). Create the Jira issue only after the
   user confirms the exact summary and metadata.
2. Record every promotion or closure by appending `<kb>/deferred-intake/closed/<item-id>.json`
   (never mutating `items/<item-id>.json`):

```bash
python3 "$SKILL/scripts/backlog_triage.py" close --kb "<kb>" --ids "<ids>" --resolution promoted --jira "<jira-key>" --steward "<steward>" --budget-tag "<budget-tag>" --note "<note>"
python3 "$SKILL/scripts/backlog_triage.py" close --kb "<kb>" --ids "<ids>" --resolution resolved-on-develop --note "<note>"
```

Use `--resolution expired` or `--resolution wont-do` for pruned items, and add `--dry-run`
to preview before writing. Push `<kb>` only after the user approves the git commit and push.
