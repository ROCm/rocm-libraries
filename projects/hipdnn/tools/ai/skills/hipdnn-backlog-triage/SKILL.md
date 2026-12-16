---
name: hipdnn-backlog-triage
description: "Run the periodic AI-assisted triage over the shared knowledge-base `deferred-intake/` queue: check every open item against current `develop` and source-PR merge status (`still-present`, `drifted`, `waiting-on-source-PR`, `resolved-on-develop`), flag 30-day expirations and 3x recurring shift-left CI/lint candidates, group surviving items into small single-risk-tier work blocks (<=500-600 LOC, <=5 items) with plain-English impact summaries, and promote human-approved blocks into one clean Jira Story per block. Use for the weekly 10-minute triage gate."
argument-hint: "kb:<dir> repo:<dir> [ref:<git-ref>] [expire-days:<days>] [out:<file>] [--dry-run]"
allowed-tools: Bash, Read, Write, Edit, Grep, Glob
---

# hipDNN Backlog Triage

`$SKILL` is the directory containing this `SKILL.md`. Execute [RUNBOOK.md](RUNBOOK.md).
This skill consumes the append-only `<kb>/deferred-intake/` queue populated by
[hipdnn-backlog-intake](../hipdnn-backlog-intake/SKILL.md) and prepares a concise, 1-page
**Weekly Triage Brief** for the rotating human facilitator's 10-minute triage gate.

Prerequisites: Python 3 and `git`. For promoting approved blocks to the main delivery Jira
project, use the host's Jira tooling (or the same two-gate confirmation flow as
[rfc-backlog](../rfc-backlog/SKILL.md)). Scripts read and write UTF-8 and LF whatever the
host's locale. On Windows, invoke Python as `python` or `py -3` rather than `python3`.

## Entry contract

Ask only for what is missing:

| Input | Notes |
|---|---|
| `<kb>` | Shared git-backed knowledge-base checkout holding `deferred-intake/` |
| `<repo>` | Local `rocm-libraries` checkout used for read-only freshness checks against `<ref>` |
| `<ref>` | Git ref to check freshness against (default: `HEAD`; typically up-to-date `develop`) |
| `<days>` | Auto-expiry threshold in days for unpromoted intake items (default: `30`) |
| `<out>` | Optional output path for the rendered Markdown triage brief |
| `--dry-run` | Run scan and brief generation only; write no `closed/<item-id>.json` files and create no Jira issues |

## Rules

- **Promote-only main Jira.** Never copy raw untriaged intake items into the main delivery
  Jira project. Mint **one** clean Jira Story (tagged with a debt-budget label or release
  milestone) only when a human explicitly approves a grouped work block.
- **Small, single-risk-tier blocks.** Cap each proposed block at 5 items (target <=500–600 LOC)
  and keep risk tiers separate (`hygiene`, `test-gap`, `defect`, `cross-project`). Tag each
  block's expected CI tier (`quick` CPU-only vs `standard`/`external` GPU).
- **Respect `waiting-on-source-PR`.** Never auto-close items whose cited files belong to an
  unmerged source PR, and never assign them to a steward until the source PR merges.
- **Explicit capacity and WIP gate.** If the team's 10–15% tech-debt budget or WIP cap
  (1–2 active blocks) is full, auto-skip block approval and process stale/duplicate closures
  only. Cross-project blocks require receiving area-owner sign-off before steward assignment.
- **No external writes without approval.** Never create Jira issues, write
  `deferred-intake/closed/<item-id>.json`, or push `<kb>` without explicit human approval
  of the exact actions.
